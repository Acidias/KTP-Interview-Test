"""
Advanced Residual Model - 3-stage 3D CNN with skip connections

Target: ~150-200K parameters
Architecture:
    Stage 1: Conv3d(2→32) + Conv3d(32→32) + MaxPool
    Stage 2: Conv3d(32→64) + Conv3d(64→64) + MaxPool + SKIP
    Stage 3: Conv3d(64→96) + Conv3d(96→96) + SKIP
    Global Pool → FC(96→48→num_classes)

Input: (B, T, K, 2) where T=frames, K=18 keypoints, 2=xy coords
Output: (B, num_classes) logits
"""

import torch
import torch.nn as nn


class AdvancedResidual(nn.Module):
    """
    Advanced 3-stage residual model for skeleton action recognition.
    ~160K parameters.
    """

    def __init__(self, num_classes=6, num_keypoints=18, num_frames=64, dropout=0.4, spatial_dropout=0.1):
        super().__init__()

        self.num_classes = num_classes
        self.num_keypoints = num_keypoints
        self.num_frames = num_frames

        # Stage 1: 2 → 32 (no skip - first stage)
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

        # Stage 2: 32 → 64 with skip connection
        self.conv2a = nn.Sequential(
            nn.Conv3d(32, 64, kernel_size=(3, 3, 1), padding=(1, 1, 0)),
            nn.BatchNorm3d(64),
            nn.ReLU(inplace=True),
        )
        self.conv2b = nn.Sequential(
            nn.Conv3d(64, 64, kernel_size=(3, 3, 1), padding=(1, 1, 0)),
            nn.BatchNorm3d(64),
        )
        self.shortcut2 = nn.Sequential(
            nn.Conv3d(32, 64, kernel_size=1, bias=False),
            nn.BatchNorm3d(64),
        )
        self.drop2 = nn.Dropout3d(spatial_dropout)
        self.pool2 = nn.MaxPool3d(kernel_size=(2, 2, 1))

        # Stage 3: 64 → 96 with skip connection
        self.conv3a = nn.Sequential(
            nn.Conv3d(64, 96, kernel_size=(3, 3, 1), padding=(1, 1, 0)),
            nn.BatchNorm3d(96),
            nn.ReLU(inplace=True),
        )
        self.conv3b = nn.Sequential(
            nn.Conv3d(96, 96, kernel_size=(3, 3, 1), padding=(1, 1, 0)),
            nn.BatchNorm3d(96),
        )
        self.shortcut3 = nn.Sequential(
            nn.Conv3d(64, 96, kernel_size=1, bias=False),
            nn.BatchNorm3d(96),
        )
        self.drop3 = nn.Dropout3d(spatial_dropout)

        self.relu = nn.ReLU(inplace=True)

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

        # Stage 1
        x = self.stage1(x)
        x = self.drop1(x)
        x = self.pool1(x)

        # Stage 2 with skip
        identity = self.shortcut2(x)
        identity = self.pool2(identity)
        x = self.conv2a(x)
        x = self.conv2b(x)
        x = self.pool2(x)
        x = self.relu(x + identity)
        x = self.drop2(x)

        # Stage 3 with skip
        identity = self.shortcut3(x)
        x = self.conv3a(x)
        x = self.conv3b(x)
        x = self.relu(x + identity)
        x = self.drop3(x)

        x = self.global_pool(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)

        return x


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == '__main__':
    model = AdvancedResidual()
    x = torch.randn(2, 64, 18, 2)
    out = model(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {out.shape}")
    print(f"Parameters: {count_parameters(model):,}")
