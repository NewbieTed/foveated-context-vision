"""
Attention modules for cross-attention fusion in dual-stream model.
"""
import torch
import torch.nn as nn
import torchvision.models as models


class SpatialFeatureExtractor(nn.Module):
    """
    ResNet encoder that preserves spatial structure.
    Inspired by Molmo: Extracts features from multiple layers for richer representations.
    Returns: (batch_size, feature_dim, H, W) where feature_dim includes multi-layer features
    """
    def __init__(self, backbone='resnet18', pretrained=True, multi_layer=True):
        super().__init__()
        
        self.multi_layer = multi_layer
        
        # Load ResNet
        if backbone == 'resnet18':
            weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
            resnet = models.resnet18(weights=weights)
            self.layer3_dim = 256
            self.layer4_dim = 512
        elif backbone == 'resnet34':
            weights = models.ResNet34_Weights.IMAGENET1K_V1 if pretrained else None
            resnet = models.resnet34(weights=weights)
            self.layer3_dim = 256
            self.layer4_dim = 512
        elif backbone == 'resnet50':
            weights = models.ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
            resnet = models.resnet50(weights=weights)
            self.layer3_dim = 1024
            self.layer4_dim = 2048
        else:
            raise ValueError(f"Unknown backbone: {backbone}")
        
        # Feature dimension: layer3 + layer4 if multi_layer, else just layer4
        self.feature_dim = (self.layer3_dim + self.layer4_dim) if multi_layer else self.layer4_dim
        
        # Remove avgpool and fc layers to preserve spatial structure
        self.conv1 = resnet.conv1
        self.bn1 = resnet.bn1
        self.relu = resnet.relu
        self.maxpool = resnet.maxpool
        self.layer1 = resnet.layer1
        self.layer2 = resnet.layer2
        self.layer3 = resnet.layer3
        self.layer4 = resnet.layer4
        # No avgpool, no fc
        
        # Projection layer to match dimensions if using multi-layer features
        if multi_layer:
            # Project layer3 to same spatial size as layer4 if needed
            self.layer3_proj = nn.Conv2d(self.layer3_dim, self.layer3_dim, 1)
    
    def forward(self, x):
        # x: (B, 3, H, W)
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        
        x = self.layer1(x)
        x = self.layer2(x)
        x3 = self.layer3(x)
        x4 = self.layer4(x3)
        
        if self.multi_layer:
            # Upsample layer3 to match layer4 spatial dimensions
            # layer3: (B, 256, 14, 14) for 224x224 input
            # layer4: (B, 512, 7, 7) for 224x224 input
            x3_upsampled = torch.nn.functional.interpolate(
                x3, size=x4.shape[2:], mode='bilinear', align_corners=False
            )
            x3_upsampled = self.layer3_proj(x3_upsampled)
            
            # Concatenate along channel dimension
            # output: (B, 768, 7, 7) for ResNet18/34
            output = torch.cat([x3_upsampled, x4], dim=1)
        else:
            # output: (B, 512, H//32, W//32)
            # For 224×224 input → (B, 512, 7, 7)
            # For 112×112 input → (B, 512, 4, 4)
            output = x4
        
        return output


class CrossAttentionLayer(nn.Module):
    """
    Cross-attention: queries from one stream, keys/values from another.
    """
    def __init__(self, dim=512, num_heads=8, dropout=0.1):
        super().__init__()
        
        self.multihead_attn = nn.MultiheadAttention(
            embed_dim=dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )
        self.norm = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 4, dim),
            nn.Dropout(dropout)
        )
        self.norm2 = nn.LayerNorm(dim)
    
    def forward(self, query_tokens, key_value_tokens):
        """
        Args:
            query_tokens: (B, N_q, dim)
            key_value_tokens: (B, N_kv, dim)
        Returns:
            query_tokens: (B, N_q, dim)
            attn_weights: (B, N_q, N_kv)
        """
        # Cross-attention
        attn_out, attn_weights = self.multihead_attn(
            query=query_tokens,
            key=key_value_tokens,
            value=key_value_tokens,
            need_weights=True,
            average_attn_weights=True
        )
        
        # Residual + norm
        query_tokens = self.norm(query_tokens + attn_out)
        
        # FFN
        ffn_out = self.ffn(query_tokens)
        query_tokens = self.norm2(query_tokens + ffn_out)
        
        return query_tokens, attn_weights


class CrossAttentionFusion(nn.Module):
    """
    Multi-layer cross-attention fusion with spatial position embeddings.
    Inspired by Molmo: Position embeddings help attention understand spatial relationships.
    Alternates between foveal→peripheral and peripheral→foveal attention.
    """
    def __init__(self, dim=512, num_heads=8, num_layers=2, dropout=0.1, 
                 foveal_spatial_size=49, peripheral_spatial_size=16):
        super().__init__()
        self.num_layers = num_layers
        
        # Spatial position embeddings (learned)
        # Inspired by Molmo: helps attention distinguish spatial locations
        self.foveal_pos_embed = nn.Parameter(torch.randn(1, foveal_spatial_size, dim) * 0.02)
        self.peripheral_pos_embed = nn.Parameter(torch.randn(1, peripheral_spatial_size, dim) * 0.02)
        
        # Foveal queries × Peripheral keys/values
        self.f2p_layers = nn.ModuleList([
            CrossAttentionLayer(dim, num_heads, dropout)
            for _ in range(num_layers)
        ])
        
        # Peripheral queries × Foveal keys/values
        self.p2f_layers = nn.ModuleList([
            CrossAttentionLayer(dim, num_heads, dropout)
            for _ in range(num_layers)
        ])
    
    def forward(self, foveal_tokens, peripheral_tokens):
        """
        Args:
            foveal_tokens: (B, 49, dim) for 224x224 input
            peripheral_tokens: (B, 16, dim) for 112x112 input
        Returns:
            foveal_tokens: (B, 49, dim)
            peripheral_tokens: (B, 16, dim)
            all_attn_weights: List of dicts with 'f2p' and 'p2f' attention weights
        """
        # Add spatial position embeddings
        foveal_tokens = foveal_tokens + self.foveal_pos_embed
        peripheral_tokens = peripheral_tokens + self.peripheral_pos_embed
        
        all_attn_weights = []
        
        for i in range(self.num_layers):
            # Foveal attends to peripheral
            foveal_tokens, f2p_weights = self.f2p_layers[i](
                foveal_tokens, peripheral_tokens
            )
            
            # Peripheral attends to foveal
            peripheral_tokens, p2f_weights = self.p2f_layers[i](
                peripheral_tokens, foveal_tokens
            )
            
            all_attn_weights.append({
                'f2p': f2p_weights,
                'p2f': p2f_weights
            })
        
        return foveal_tokens, peripheral_tokens, all_attn_weights
