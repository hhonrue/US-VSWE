"""
创新网络模块 - 用于增强Pix2Pix生成器
这个模块放在U-Net之外，作为论文的创新点
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class FeatureEnhancementModule(nn.Module):
    """
    特征增强模块（Feature Enhancement Module, FEM）
    
    创新点：在U-Net输出后添加一个轻量级的特征增强模块，
    通过通道注意力和空间注意力机制，自适应地增强重要特征，
    提升从灰阶图到弹性图的转换质量。
    
    这个模块设计简洁但有效，包含：
    1. 通道注意力 - 关注重要的特征通道
    2. 空间注意力 - 关注重要的空间位置
    3. 残差连接 - 保持原始信息
    """
    def __init__(self, channels=3, reduction=4):
        super(FeatureEnhancementModule, self).__init__()
        
        # 确保reduction不会导致中间通道数为0
        # 当channels=3, reduction=4时，channels//reduction=0，这是无效的
        # 使用max(1, channels // reduction)确保至少为1
        hidden_channels = max(1, channels // reduction)
        
        # 通道注意力分支
        self.channel_attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, hidden_channels, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, channels, 1, bias=False),
            nn.Sigmoid()
        )
        
        # 空间注意力分支
        self.spatial_attention = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False),
            nn.Sigmoid()
        )
        
        # 特征细化卷积
        self.refine_conv = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels)
        )
        
    def forward(self, x):
        """
        Args:
            x: U-Net的输出特征图 [B, C, H, W]
        Returns:
            enhanced: 增强后的特征图 [B, C, H, W]
        """
        # 1. 通道注意力
        ca = self.channel_attention(x)
        x_ca = x * ca
        
        # 2. 空间注意力
        avg_out = torch.mean(x_ca, dim=1, keepdim=True)
        max_out, _ = torch.max(x_ca, dim=1, keepdim=True)
        spatial_input = torch.cat([avg_out, max_out], dim=1)
        sa = self.spatial_attention(spatial_input)
        x_sa = x_ca * sa
        
        # 3. 特征细化 + 残差连接
        refined = self.refine_conv(x_sa)
        enhanced = x_sa + refined  # 残差连接
        
        return enhanced
