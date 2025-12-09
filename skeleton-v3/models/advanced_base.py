"""
Advanced Base Model - 3-stage 3D CNN

Target: ~150-200K parameters
Architecture:
    Stage 1: Conv3d(2→32) + Conv3d(32→32) + MaxPool
    Stage 2: Conv3d(32→64) + Conv3d(64→64) + MaxPool
    Stage 3: Conv3d(64→96) + Conv3d(96→96)
    Global Pool → FC(96→48→num_classes)

Input: (B, T, K, 2) where T=frames, K=18 keypoints, 2=xy coords
Output: (B, num_classes) logits
"""

import torch
import torch.nn as nn


class AdvancedBase(nn.Module):
    """
    Advanced 3-stage base model for skeleton action recognition.
    ~150-200K parameters.
    """

    def __init__(self, num_classes=6, num_keypoints=18, num_frames=64, dropout=0.4, spatial_dropout=0.1):
        super().__init__()

        self.num_classes = num_classes
        self.num_keypoints = num_keypoints
        self.num_frames = num_frames

        # Stage 1: 2 → 32
        self.stage1 = nn.Sequential(
            nn.Conv3d(2, 32, kernel_size=(3, 3, 1), padding=(1, 1, 0)),
            nn.BatchNorm3d(32),
            nn.ReLU(inplace=True),
            nn.Conv3d(32, 32, kernel_size=(3, 3, 1), padding=(1, 1, 0)),
            nn.BatchNorm3d(32),
            nn.ReLU(inplace=True),
        )
        self.drop1 = nn.Dropout3d(spatial_dropout)
        self.pool1 = nn.MaxPool3d(kernel_size=(2, 2, 1))

        # Stage 2: 32 → 64
        self.stage2 = nn.Sequential(
            nn.Conv3d(32, 64, kernel_size=(3, 3, 1), padding=(1, 1, 0)),
            nn.BatchNorm3d(64),
            nn.ReLU(inplace=True),
            nn.Conv3d(64, 64, kernel_size=(3, 3, 1), padding=(1, 1, 0)),
            nn.BatchNorm3d(64),
            nn.ReLU(inplace=True),
        )
        self.drop2 = nn.Dropout3d(spatial_dropout)
        self.pool2 = nn.MaxPool3d(kernel_size=(2, 2, 1))

        # Stage 3: 64 → 96
        self.stage3 = nn.Sequential(
            nn.Conv3d(64, 96, kernel_size=(3, 3, 1), padding=(1, 1, 0)),
            nn.BatchNorm3d(96),
            nn.ReLU(inplace=True),
            nn.Conv3d(96, 96, kernel_size=(3, 3, 1), padding=(1, 1, 0)),
            nn.BatchNorm3d(96),
            nn.ReLU(inplace=True),
        )
        self.drop3 = nn.Dropout3d(spatial_dropout)

        # Global pooling
        self.global_pool = nn.AdaptiveAvgPool3d(1)

        # Classifier with hidden layer
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(96, 48),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout * 0.5),
            nn.Linear(48, num_classes)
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
        """
        Args:
            x: (B, T, K, 2) skeleton sequence
        Returns:
            (B, num_classes) logits
        """
        # Reshape: (B, T, K, 2) → (B, 2, T, K, 1)
        x = x.permute(0, 3, 1, 2).unsqueeze(-1)

        x = self.stage1(x)
        x = self.drop1(x)
        x = self.pool1(x)

        x = self.stage2(x)
        x = self.drop2(x)
        x = self.pool2(x)

        x = self.stage3(x)
        x = self.drop3(x)

        x = self.global_pool(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)

        return x


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == '__main__':
    model = AdvancedBase()
    x = torch.randn(2, 64, 18, 2)
    out = model(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {out.shape}")
    print(f"Parameters: {count_parameters(model):,}")
