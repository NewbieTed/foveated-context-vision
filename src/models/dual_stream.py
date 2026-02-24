import torch
import torch.nn as nn
import torch.nn.functional as F
from .backbones import FeatureExtractor
from .cross_attention_model import CrossAttentionDualStream


class DualStreamModel(nn.Module):
    """Dual-stream model with foveal and peripheral encoders."""
    
    def __init__(
        self,
        num_classes: int,
        backbone: str = 'resnet18',
        pretrained: bool = True,
        dropout: float = 0.2,
        fusion_method: str = 'concat'
    ):
        super().__init__()
        
        self.fusion_method = fusion_method
        
        # Foveal encoder
        self.fovea_encoder = FeatureExtractor(backbone, pretrained)
        fovea_dim = self.fovea_encoder.feature_dim
        
        # Peripheral encoder
        self.periphery_encoder = FeatureExtractor(backbone, pretrained)
        periphery_dim = self.periphery_encoder.feature_dim
        
        # Fusion and classifier
        if fusion_method == 'concat':
            combined_dim = fovea_dim + periphery_dim
        elif fusion_method == 'sum':
            # Project to same dimension for sum
            self.fovea_proj = nn.Linear(fovea_dim, fovea_dim)
            self.periphery_proj = nn.Linear(periphery_dim, fovea_dim)
            combined_dim = fovea_dim
        else:
            raise ValueError(f"Unknown fusion method: {fusion_method}")
        
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(combined_dim, num_classes)
    
    def forward(self, fovea, periphery):
        # Encode both views
        z_fovea = self.fovea_encoder(fovea)
        z_periphery = self.periphery_encoder(periphery)
        
        # Fuse features
        if self.fusion_method == 'concat':
            z = torch.cat([z_fovea, z_periphery], dim=1)
        elif self.fusion_method == 'sum':
            z_fovea = self.fovea_proj(z_fovea)
            z_periphery = self.periphery_proj(z_periphery)
            z = z_fovea + z_periphery
        
        # Classify
        z = self.dropout(z)
        logits = self.classifier(z)
        
        return logits
    
    def extract_fovea_crop(self, image_tensor, bbox):
        """Extract foveal crop from image tensor."""
        batch_size = image_tensor.shape[0]
        crops = []
        
        for i in range(batch_size):
            x_min, y_min, x_max, y_max = bbox[i]
            crop = image_tensor[i:i+1, :, y_min:y_max, x_min:x_max]
            # Resize to expected fovea size
            crop = F.interpolate(crop, size=(224, 224), mode='bilinear', align_corners=False)
            crops.append(crop)
        
        return torch.cat(crops, dim=0)
    
    def extract_periphery(self, image_tensor, periphery_size=112):
        """Extract peripheral view by downsampling."""
        return F.interpolate(image_tensor, size=(periphery_size, periphery_size), 
                           mode='bilinear', align_corners=False)


class BaselineFullModel(nn.Module):
    """Baseline model using full image."""
    
    def __init__(
        self,
        num_classes: int,
        backbone: str = 'resnet18',
        pretrained: bool = True,
        dropout: float = 0.2
    ):
        super().__init__()
        
        self.encoder = FeatureExtractor(backbone, pretrained)
        feature_dim = self.encoder.feature_dim
        
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(feature_dim, num_classes)
    
    def forward(self, x):
        z = self.encoder(x)
        z = self.dropout(z)
        logits = self.classifier(z)
        return logits


class BaselineCropModel(nn.Module):
    """Baseline model using only foveal crop."""
    
    def __init__(
        self,
        num_classes: int,
        backbone: str = 'resnet18',
        pretrained: bool = True,
        dropout: float = 0.2
    ):
        super().__init__()
        
        self.encoder = FeatureExtractor(backbone, pretrained)
        feature_dim = self.encoder.feature_dim
        
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(feature_dim, num_classes)
    
    def forward(self, x):
        z = self.encoder(x)
        z = self.dropout(z)
        logits = self.classifier(z)
        return logits
    
    def extract_fovea_crop(self, image_tensor, bbox):
        """Extract foveal crop from image tensor."""
        batch_size = image_tensor.shape[0]
        crops = []
        
        for i in range(batch_size):
            x_min, y_min, x_max, y_max = bbox[i]
            crop = image_tensor[i:i+1, :, y_min:y_max, x_min:x_max]
            crop = F.interpolate(crop, size=(224, 224), mode='bilinear', align_corners=False)
            crops.append(crop)
        
        return torch.cat(crops, dim=0)


def create_model(config: dict, num_classes: int) -> nn.Module:
    """Factory function to create model based on config."""
    model_type = config.get('model_type', 'dual_stream')
    backbone = config.get('backbone', 'resnet18')
    pretrained = config.get('pretrained', True)
    dropout = config.get('dropout', 0.2)
    
    if model_type == 'dual_stream':
        fusion_method = config.get('fusion_method', 'concat')
        return DualStreamModel(num_classes, backbone, pretrained, dropout, fusion_method)
    elif model_type == 'cross_attention':
        # Cross-attention specific parameters
        num_attn_layers = config.get('num_attn_layers', 2)
        num_attn_heads = config.get('num_attn_heads', 8)
        attn_dropout = config.get('attn_dropout', 0.1)
        classifier_dropout = config.get('classifier_dropout', dropout)
        
        # Molmo-inspired improvements
        freeze_encoders = config.get('freeze_encoders', False)
        multi_layer_features = config.get('multi_layer_features', True)
        
        return CrossAttentionDualStream(
            num_classes=num_classes,
            backbone=backbone,
            pretrained=pretrained,
            num_attn_layers=num_attn_layers,
            num_attn_heads=num_attn_heads,
            attn_dropout=attn_dropout,
            classifier_dropout=classifier_dropout,
            freeze_encoders=freeze_encoders,
            multi_layer_features=multi_layer_features
        )
    elif model_type in ['baseline_full', 'baseline_resnet34']:
        return BaselineFullModel(num_classes, backbone, pretrained, dropout)
    elif model_type == 'baseline_crop':
        return BaselineCropModel(num_classes, backbone, pretrained, dropout)
    else:
        raise ValueError(f"Unknown model type: {model_type}")
