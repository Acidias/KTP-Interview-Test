"""
KTH Skeleton Dataset

Handles loading, preprocessing, and augmentation of skeleton sequences.
Anatomical normalization is OPTIONAL to test its effect on training.

OpenPose COCO 18-keypoint format.
"""

import numpy as np
import torch
from torch.utils.data import Dataset
from pathlib import Path


class KTHSkeletonDataset(Dataset):
    """
    KTH Skeleton Dataset with optional anatomical normalization.

    Preprocessing pipeline:
        1. Load skeleton sequence (T, K, 2)
        2. Sample fixed number of frames
        3. [OPTIONAL] Anatomical normalization (center + scale)
        4. [TRAIN ONLY] Data augmentation
        5. Convert to tensor
    """

    CLASSES = ['boxing', 'handclapping', 'handwaving', 'jogging', 'running', 'walking']
    CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}

    # OpenPose COCO keypoint indices
    NECK = 1
    SHOULDER_RIGHT = 2
    SHOULDER_LEFT = 5
    HIP_RIGHT = 8
    HIP_LEFT = 11

    def __init__(
        self,
        skeleton_dir,
        split='train',
        num_frames=64,
        normalize=True,
        augment=True,
    ):
        """
        Args:
            skeleton_dir: Path to skeleton cache directory (contains class subdirs)
            split: 'train', 'val', or 'test'
            num_frames: Number of frames to sample per sequence
            normalize: Whether to apply anatomical normalization
            augment: Whether to apply data augmentation (only for training)
        """
        self.skeleton_dir = Path(skeleton_dir)
        self.split = split
        self.num_frames = num_frames
        self.normalize = normalize
        self.augment = augment and (split == 'train')

        # Standard KTH person splits
        if split == 'train':
            self.persons = list(range(1, 17))   # persons 01-16
        elif split == 'val':
            self.persons = list(range(17, 22))  # persons 17-21
        elif split == 'test':
            self.persons = list(range(22, 26))  # persons 22-25
        else:
            raise ValueError(f"Unknown split: {split}")

        # Load samples
        self.samples = []
        for class_name in self.CLASSES:
            class_dir = self.skeleton_dir / class_name
            if not class_dir.exists():
                continue

            for npy_file in class_dir.glob("*.npy"):
                filename = npy_file.stem
                try:
                    person_id = int(filename.split('_')[0].replace('person', ''))
                except (ValueError, IndexError):
                    continue

                if person_id in self.persons:
                    self.samples.append({
                        'path': str(npy_file),
                        'class': class_name,
                        'label': self.CLASS_TO_IDX[class_name],
                        'person': person_id,
                    })

        norm_str = "WITH" if normalize else "WITHOUT"
        print(f"[{split.upper()}] Loaded {len(self.samples)} samples ({norm_str} anatomical normalization)")

    def __len__(self):
        return len(self.samples)

    def _sample_frames(self, skeleton, num_frames):
        """Sample fixed number of frames from variable-length sequence."""
        T = skeleton.shape[0]

        if T >= num_frames:
            # Uniform sampling
            indices = np.linspace(0, T - 1, num_frames, dtype=int)
        else:
            # Loop padding
            indices = np.arange(num_frames) % T

        return skeleton[indices]

    def _normalize_anatomical(self, skeleton):
        """
        Anatomical normalization:
            1. Center on hip midpoint
            2. Scale by torso length (shoulder-to-hip distance)

        This makes the model invariant to person size and position in frame.
        """
        # Center on hip midpoint
        hip_mid = (skeleton[:, self.HIP_LEFT, :] + skeleton[:, self.HIP_RIGHT, :]) / 2
        skeleton = skeleton - hip_mid[:, np.newaxis, :]

        # Scale by torso length (shoulder-to-hip distance)
        left_torso = np.linalg.norm(
            skeleton[:, self.SHOULDER_LEFT, :] - skeleton[:, self.HIP_LEFT, :], axis=1
        )
        right_torso = np.linalg.norm(
            skeleton[:, self.SHOULDER_RIGHT, :] - skeleton[:, self.HIP_RIGHT, :], axis=1
        )
        torso_mean = ((left_torso + right_torso) / 2).mean()

        if torso_mean > 1e-6:
            skeleton = skeleton / torso_mean

        return skeleton

    def _augment(self, skeleton):
        """
        Data augmentation for skeleton sequences.

        Applied augmentations:
            - Horizontal flip (50% chance)
            - Random rotation (±15 degrees)
            - Random scaling (0.9-1.1x)
            - Random noise (std=0.01)
        """
        # Horizontal flip
        if np.random.rand() < 0.5:
            skeleton[:, :, 0] = -skeleton[:, :, 0]
            # Swap left/right keypoints
            swap_pairs = [
                (2, 5),    # shoulders
                (3, 6),    # elbows
                (4, 7),    # wrists
                (8, 11),   # hips
                (9, 12),   # knees
                (10, 13),  # ankles
                (14, 15),  # eyes
                (16, 17),  # ears
            ]
            for l, r in swap_pairs:
                skeleton[:, [l, r]] = skeleton[:, [r, l]]

        # Random rotation (±15 degrees)
        angle = np.random.uniform(-15, 15) * np.pi / 180
        cos_a, sin_a = np.cos(angle), np.sin(angle)
        rot = np.array([[cos_a, -sin_a], [sin_a, cos_a]])
        skeleton = skeleton @ rot

        # Random scaling (0.9-1.1x)
        scale = np.random.uniform(0.9, 1.1)
        skeleton = skeleton * scale

        # Random noise
        skeleton = skeleton + np.random.randn(*skeleton.shape) * 0.01

        return skeleton

    def __getitem__(self, idx):
        sample = self.samples[idx]

        # Load skeleton: (T, K, 2)
        skeleton = np.load(sample['path']).astype(np.float32)

        # Sample frames
        skeleton = self._sample_frames(skeleton, self.num_frames)

        # Optional anatomical normalization
        if self.normalize:
            skeleton = self._normalize_anatomical(skeleton)

        # Optional augmentation (training only)
        if self.augment:
            skeleton = self._augment(skeleton)

        # Convert to tensor
        skeleton = torch.from_numpy(skeleton.astype(np.float32))
        label = torch.tensor(sample['label'], dtype=torch.long)

        return skeleton, label


def get_dataloaders(
    skeleton_dir,
    batch_size=32,
    num_frames=64,
    normalize=True,
    num_workers=4,
    seed=42,
):
    """
    Create train/val/test dataloaders.

    Args:
        skeleton_dir: Path to skeleton cache
        batch_size: Batch size
        num_frames: Number of frames per sequence
        normalize: Whether to use anatomical normalization
        num_workers: Number of dataloader workers
        seed: Random seed for reproducibility

    Returns:
        train_loader, val_loader, test_loader
    """
    train_dataset = KTHSkeletonDataset(
        skeleton_dir, split='train', num_frames=num_frames,
        normalize=normalize, augment=True
    )
    val_dataset = KTHSkeletonDataset(
        skeleton_dir, split='val', num_frames=num_frames,
        normalize=normalize, augment=False
    )
    test_dataset = KTHSkeletonDataset(
        skeleton_dir, split='test', num_frames=num_frames,
        normalize=normalize, augment=False
    )

    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True,
        generator=torch.Generator().manual_seed(seed)
    )
    val_loader = torch.utils.data.DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True
    )
    test_loader = torch.utils.data.DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True
    )

    return train_loader, val_loader, test_loader
