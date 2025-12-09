"""
Tiny SE Model - Ultra-minimal single-stage 3D CNN with SE block

Target: ~12-18K parameters
Architecture:
    Single Stage: Conv3d(2→16) + Conv3d(16→32) + SE + MaxPool
    Global Pool → FC(32→num_classes)

Input: (B, T, K, 2) where T=frames, K=18 keypoints, 2=xy coords
Output: (B, num_classes) logits
"""

import torch
import torch.nn as nn


class SEBlock3D(nn.Module):
    """Squeeze-and-Excitation block for 3D features."""

    def __init__(self, channels, reduction=4):
        super().__init__()
        self.squeeze = nn.AdaptiveAvgPool3d(1)
        self.excitation = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _, _ = x.size()
        y = self.squeeze(x).view(b, c)
        y = self.excitation(y).view(b, c, 1, 1, 1)
        return x * y


class TinySE(nn.Module):
    """
    Ultra-minimal single-stage model with SE.
    ~12-18K parameters.
    """

    def __init__(self, num_classes=6, num_keypoints=18, num_frames=64, dropout=0.2):
        super().__init__()

        self.num_classes = num_classes
        self.num_keypoints = num_keypoints
        self.num_frames = num_frames

        # Single stage: 2 → 16 → 32 with SE
        self.conv1 = nn.Sequential(
            nn.Conv3d(2, 16, kernel_size=(3, 3, 1), padding=(1, 1, 0)),
            nn.BatchNorm3d(16),
            nn.ReLU(inplace=True),
        )

        self.conv2 = nn.Sequential(
            nn.Conv3d(16, 32, kernel_size=(3, 3, 1), padding=(1, 1, 0)),
            nn.BatchNorm3d(32),
            nn.ReLU(inplace=True),
        )

        self.se = SEBlock3D(32, reduction=4)
        self.pool = nn.MaxPool3d(kernel_size=(2, 2, 1))

        # Global pooling
        self.global_pool = nn.AdaptiveAvgPool3d(1)

        # Simple classifier
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(32, num_classes)
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv3d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm3d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x):
        # Reshape: (B, T, K, 2) → (B, 2, T, K, 1)
        x = x.permute(0, 3, 1, 2).unsqueeze(-1)

        x = self.conv1(x)
        x = self.conv2(x)
        x = self.se(x)
        x = self.pool(x)

        x = self.global_pool(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)

        return x


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == '__main__':
    model = TinySE()
    x = torch.randn(2, 64, 18, 2)
    out = model(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {out.shape}")
    print(f"Parameters: {count_parameters(model):,}")
