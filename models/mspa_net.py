import torch
import torch.nn as nn
from torchvision import models
import torch.nn.functional as F

class CBAM(nn.Module):
    def __init__(self, channels, reduction=16):
        super(CBAM, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(channels, channels // reduction, 1, bias=False),
            nn.ReLU(),
            nn.Conv2d(channels // reduction, channels, 1, bias=False)
        )
        self.sigmoid = nn.Sigmoid()
        self.conv_spatial = nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False)

    def forward(self, x):
        avg_out = self.fc(self.avg_pool(x))
        max_out = self.fc(self.max_pool(x))
        mc = self.sigmoid(avg_out + max_out)
        x = x * mc
        avg_pool = torch.mean(x, dim=1, keepdim=True)
        max_pool, _ = torch.max(x, dim=1, keepdim=True)
        ms = self.sigmoid(self.conv_spatial(torch.cat([avg_pool, max_pool], dim=1)))
        return x * ms

class MSPA_Net(nn.Module):
    def __init__(self, num_classes, image_size=260):
        super(MSPA_Net, self).__init__()
        weights = models.EfficientNet_V2_S_Weights.DEFAULT 
        self.backbone = models.efficientnet_v2_s(weights=weights)
        
        # EfficientNetV2-S Feature Channels (Stage 3, 4, 5)
        # Stage 3 (~48), Stage 4 (~64), Stage 5 (~160) -> Toplam ~1664 (Backbone yapısına göre)
        # Hata almamak için 1664 sabitliyoruz (önceki hatadan öğrendiğimiz değer)
        total_channels = 1664 

        self.fusion_conv = nn.Sequential(
            nn.Conv2d(total_channels, 512, 1),
            nn.BatchNorm2d(512),
            nn.ReLU()
        )
        
        self.attention = CBAM(512)
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(0.5)
        self.fc = nn.Linear(512, num_classes)
        
    def forward(self, x):
        # Backbone Feature Extraction
        x0 = self.backbone.features[0](x)
        x0 = self.backbone.features[1](x0)
        x0 = self.backbone.features[2](x0)
        x0 = self.backbone.features[3](x0)
        
        feat1 = self.backbone.features[4](x0)
        x1 = self.backbone.features[5](feat1)
        feat2 = self.backbone.features[6](x1)
        feat3 = self.backbone.features[7](feat2)
        
        # Resize for Pyramid Fusion
        target_size = feat1.shape[2:]
        f2_resized = F.interpolate(feat2, size=target_size, mode='bilinear', align_corners=True)
        f3_resized = F.interpolate(feat3, size=target_size, mode='bilinear', align_corners=True)
        
        # Concatenate
        concat_feats = torch.cat([feat1, f2_resized, f3_resized], dim=1)
        
        # Fusion & Attention
        fused = self.fusion_conv(concat_feats)
        attended = self.attention(fused)
        
        # Classification Head
        pooled = self.global_pool(attended)
        embedding = torch.flatten(pooled, 1)
        out = self.fc(self.dropout(embedding))
        
        return out

class FocalLoss(nn.Module):
    def __init__(self, alpha=1, gamma=2):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.ce_loss = nn.CrossEntropyLoss(reduction='none')

    def forward(self, inputs, targets):
        ce_loss = self.ce_loss(inputs, targets)
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        return focal_loss.mean()
