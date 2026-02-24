"""
Cross-attention dual-stream model for foveated vision.
"""
import torch
import torch.nn as nn
from .attention_modules import SpatialFeatureExtractor, CrossAttentionFusion


class CrossAttentionDualStream(nn.Module):
    """
    Dual-stream model with cross-attention fusion.
    Preserves spatial structure and uses attention to fuse foveal and peripheral streams.
    """
    def __init__(
        self,
        num_classes=37,
        backbone='resnet18',
        pretrained=True,
        num_attn_layers=2,
        num_attn_heads=8,
        attn_dropout=0.1,
        classifier_dropout=0.2,
        freeze_encoders=False,
        multi_layer_features=True
    ):
        super().__init__()
        
        # Spatial feature extractors with multi-layer features (inspired by Molmo)
        self.foveal_encoder = SpatialFeatureExtractor(backbone, pretrained, multi_layer=multi_layer_features)
        self.peripheral_encoder = SpatialFeatureExtractor(backbone, pretrained, multi_layer=multi_layer_features)
        
        feature_dim = self.foveal_encoder.feature_dim
        
        # Freeze encoders if specified (inspired by Molmo's component-wise training)
        if freeze_encoders:
            for param in self.foveal_encoder.parameters():
                param.requires_grad = False
            for param in self.peripheral_encoder.parameters():
                param.requires_grad = False
        
        # Cross-attention fusion with position embeddings
        self.fusion = CrossAttentionFusion(
            dim=feature_dim,
            num_heads=num_attn_heads,
            num_layers=num_attn_layers,
            dropout=attn_dropout,
            foveal_spatial_size=49,  # 7x7
            peripheral_spatial_size=16  # 4x4
        )
        
        # Classifier
        # Input: concatenation of mean-pooled foveal and peripheral tokens
        self.dropout = nn.Dropout(classifier_dropout)
        self.classifier = nn.Linear(feature_dim * 2, num_classes)
    
    def forward(self, foveal_img, peripheral_img, return_attention=False):
        """
        Args:
            foveal_img: (B, 3, 224, 224)
            peripheral_img: (B, 3, 112, 112)
            return_attention: If True, return attention weights
        Returns:
            logits: (B, num_classes)
            attn_weights (optional): List of attention weight dicts
        """
        # Extract spatial features
        foveal_features = self.foveal_encoder(foveal_img)
        # foveal_features: (B, 512, 7, 7)
        
        peripheral_features = self.peripheral_encoder(peripheral_img)
        # peripheral_features: (B, 512, 4, 4)
        
        # Flatten to token sequences
        B = foveal_features.shape[0]
        foveal_tokens = foveal_features.flatten(2).transpose(1, 2)
        # foveal_tokens: (B, 49, 512)
        
        peripheral_tokens = peripheral_features.flatten(2).transpose(1, 2)
        # peripheral_tokens: (B, 16, 512)
        
        # Cross-attention fusion
        foveal_tokens, peripheral_tokens, attn_weights = self.fusion(
            foveal_tokens, peripheral_tokens
        )
        
        # Aggregate tokens (mean pooling)
        fused_features = torch.cat([
            foveal_tokens.mean(dim=1),
            peripheral_tokens.mean(dim=1)
        ], dim=1)
        # fused_features: (B, 1024)
        
        # Classify
        fused_features = self.dropout(fused_features)
        logits = self.classifier(fused_features)
        
        if return_attention:
            return logits, attn_weights
        return logits
