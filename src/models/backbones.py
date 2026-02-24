import torch
import torch.nn as nn
import torchvision.models as models


def get_backbone(name: str = 'resnet18', pretrained: bool = True) -> nn.Module:
    """
    Get a backbone model without the final classifier.
    Returns feature extractor that outputs a fixed-size feature vector.
    """
    if name == 'resnet18':
        weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.resnet18(weights=weights)
        # Remove final FC layer
        feature_dim = model.fc.in_features
        model.fc = nn.Identity()
        return model, feature_dim
    elif name == 'resnet34':
        weights = models.ResNet34_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.resnet34(weights=weights)
        feature_dim = model.fc.in_features
        model.fc = nn.Identity()
        return model, feature_dim
    elif name == 'resnet50':
        weights = models.ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.resnet50(weights=weights)
        feature_dim = model.fc.in_features
        model.fc = nn.Identity()
        return model, feature_dim
    else:
        raise ValueError(f"Unknown backbone: {name}")


class FeatureExtractor(nn.Module):
    """Wrapper for backbone that ensures consistent output."""
    
    def __init__(self, backbone_name: str = 'resnet18', pretrained: bool = True):
        super().__init__()
        self.backbone, self.feature_dim = get_backbone(backbone_name, pretrained)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
    
    def forward(self, x):
        # Forward through backbone
        features = self.backbone(x)
        
        # If output is spatial (e.g., from intermediate layer), pool it
        if len(features.shape) == 4:
            features = self.pool(features)
            features = features.flatten(1)
        
        return features
