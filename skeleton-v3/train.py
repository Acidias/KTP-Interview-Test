#!/usr/bin/env python3
"""
Unified Training Script for Skeleton Action Recognition

All models use the same training pipeline:
- Same optimizer (AdamW)
- Same scheduler (CosineAnnealingLR)
- Same augmentation
- Same loss function
- Mixed precision training

The ONLY difference is the model architecture and optional anatomical normalization.

Tracks:
- Training/validation metrics per epoch
- Time per epoch and total training time
- GPU memory usage
- Model throughput (samples/sec)

Usage:
    python train.py --model minimal_base --normalize
    python train.py --model advanced_se --no-normalize
    python train.py --model all --normalize  # Train all models
"""

import os
import sys
import json
import random
import argparse
import time
from pathlib import Path
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.amp import autocast, GradScaler
from tqdm import tqdm

# Local imports
from dataset import get_dataloaders, KTHSkeletonDataset
from models import get_model, count_parameters, MODELS


# =============================================================================
# GPU/Resource Monitoring
# =============================================================================

def get_gpu_memory_mb():
    """Get current GPU memory usage in MB."""
    if torch.cuda.is_available():
        return torch.cuda.memory_allocated() / 1024 / 1024
    return 0

def get_gpu_memory_peak_mb():
    """Get peak GPU memory usage in MB."""
    if torch.cuda.is_available():
        return torch.cuda.max_memory_allocated() / 1024 / 1024
    return 0

def reset_gpu_memory_stats():
    """Reset GPU memory statistics."""
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

def get_gpu_info():
    """Get GPU information."""
    if torch.cuda.is_available():
        return {
            'name': torch.cuda.get_device_name(0),
            'total_memory_mb': torch.cuda.get_device_properties(0).total_memory / 1024 / 1024,
        }
    return {'name': 'CPU', 'total_memory_mb': 0}


# =============================================================================
# Reproducibility
# =============================================================================

def set_seed(seed=42):
    """Set random seed for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# =============================================================================
# Training Functions
# =============================================================================

def train_epoch(model, loader, criterion, optimizer, scaler, device):
    """Train for one epoch with timing."""
    model.train()
    total_loss = 0
    correct = 0
    total = 0

    epoch_start = time.time()
    pbar = tqdm(loader, desc="Training", leave=False)
    for data, target in pbar:
        data, target = data.to(device), target.to(device)

        optimizer.zero_grad()

        with autocast('cuda'):
            output = model(data)
            loss = criterion(output, target)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item()
        _, predicted = output.max(1)
        total += target.size(0)
        correct += predicted.eq(target).sum().item()

        pbar.set_postfix({
            'loss': f'{loss.item():.3f}',
            'acc': f'{100.*correct/total:.1f}%'
        })

    epoch_time = time.time() - epoch_start
    samples_per_sec = total / epoch_time

    return {
        'loss': total_loss / len(loader),
        'acc': 100. * correct / total,
        'time': epoch_time,
        'samples_per_sec': samples_per_sec,
    }


def validate(model, loader, criterion, device):
    """Validate model with timing."""
    model.eval()
    total_loss = 0
    correct = 0
    total = 0

    val_start = time.time()
    with torch.no_grad():
        for data, target in loader:
            data, target = data.to(device), target.to(device)

            with autocast('cuda'):
                output = model(data)
                loss = criterion(output, target)

            total_loss += loss.item()
            _, predicted = output.max(1)
            total += target.size(0)
            correct += predicted.eq(target).sum().item()

    val_time = time.time() - val_start

    return {
        'loss': total_loss / len(loader),
        'acc': 100. * correct / total,
        'time': val_time,
    }


def test_model(model, loader, device):
    """Test model and return per-class accuracy."""
    model.eval()
    correct = 0
    total = 0
    class_correct = [0] * 6
    class_total = [0] * 6

    with torch.no_grad():
        for data, target in loader:
            data, target = data.to(device), target.to(device)

            with autocast('cuda'):
                output = model(data)

            _, predicted = output.max(1)
            total += target.size(0)
            correct += predicted.eq(target).sum().item()

            for i in range(target.size(0)):
                label = target[i].item()
                class_total[label] += 1
                if predicted[i] == label:
                    class_correct[label] += 1

    overall_acc = 100. * correct / total
    class_acc = {
        KTHSkeletonDataset.CLASSES[i]: 100. * class_correct[i] / max(class_total[i], 1)
        for i in range(6)
    }

    return overall_acc, class_acc


# =============================================================================
# Main Training Function
# =============================================================================

def train_model(model_name, args):
    """Train a single model with comprehensive stats tracking."""
    set_seed(args.seed)
    reset_gpu_memory_stats()

    norm_str = "WITH" if args.normalize else "WITHOUT"
    print(f"\n{'='*60}")
    print(f"Training: {model_name.upper()} ({norm_str} normalization)")
    print(f"{'='*60}")

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    gpu_info = get_gpu_info()
    print(f"Device: {device}")
    if device.type == 'cuda':
        print(f"GPU: {gpu_info['name']} ({gpu_info['total_memory_mb']:.0f} MB)")

    # Create dataloaders
    train_loader, val_loader, test_loader = get_dataloaders(
        args.skeleton_dir,
        batch_size=args.batch_size,
        num_frames=args.num_frames,
        normalize=args.normalize,
        num_workers=args.num_workers,
        seed=args.seed,
    )

    # Create model
    model = get_model(model_name, num_classes=6, num_keypoints=18, num_frames=args.num_frames)
    model = model.to(device)

    num_params = count_parameters(model)
    print(f"Parameters: {num_params:,}")

    # Loss, optimizer, scheduler (SAME FOR ALL MODELS)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = GradScaler()

    # Training state
    best_val_acc = 0
    best_epoch = 0

    # Comprehensive history tracking
    history = {
        'train_loss': [],
        'train_acc': [],
        'val_loss': [],
        'val_acc': [],
        'train_time': [],
        'val_time': [],
        'epoch_time': [],
        'samples_per_sec': [],
        'learning_rate': [],
        'gpu_memory_mb': [],
    }

    # Create checkpoint directory
    norm_suffix = "norm" if args.normalize else "nonorm"
    checkpoint_dir = Path(args.checkpoint_dir) / f"{model_name}_{norm_suffix}"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    print(f"\nTraining for {args.epochs} epochs...")
    print("-" * 70)
    print(f"{'Epoch':>5} {'Train%':>8} {'Val%':>8} {'Time':>8} {'Samp/s':>8} {'GPU MB':>8} {'LR':>10}")
    print("-" * 70)

    training_start_time = time.time()

    for epoch in range(1, args.epochs + 1):
        epoch_start = time.time()

        # Train
        train_stats = train_epoch(model, train_loader, criterion, optimizer, scaler, device)

        # Validate
        val_stats = validate(model, val_loader, criterion, device)

        scheduler.step()

        # Get current stats
        epoch_time = time.time() - epoch_start
        lr = optimizer.param_groups[0]['lr']
        gpu_mem = get_gpu_memory_mb()

        # Record history
        history['train_loss'].append(train_stats['loss'])
        history['train_acc'].append(train_stats['acc'])
        history['val_loss'].append(val_stats['loss'])
        history['val_acc'].append(val_stats['acc'])
        history['train_time'].append(train_stats['time'])
        history['val_time'].append(val_stats['time'])
        history['epoch_time'].append(epoch_time)
        history['samples_per_sec'].append(train_stats['samples_per_sec'])
        history['learning_rate'].append(lr)
        history['gpu_memory_mb'].append(gpu_mem)

        # Print progress
        print(f"{epoch:>5} {train_stats['acc']:>7.1f}% {val_stats['acc']:>7.1f}% "
              f"{epoch_time:>7.1f}s {train_stats['samples_per_sec']:>7.0f} "
              f"{gpu_mem:>7.0f} {lr:>10.6f}", end="")

        if val_stats['acc'] > best_val_acc:
            best_val_acc = val_stats['acc']
            best_epoch = epoch
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': val_stats['acc'],
                'train_acc': train_stats['acc'],
            }, checkpoint_dir / 'best_model.pth')
            print(" *BEST*")
        else:
            print()

        # Save history after each epoch (for monitoring)
        with open(checkpoint_dir / 'history.json', 'w') as f:
            json.dump(history, f, indent=2)

        # Early stopping
        if epoch - best_epoch >= args.patience:
            print(f"\nEarly stopping at epoch {epoch}")
            break

    total_training_time = time.time() - training_start_time
    gpu_peak_memory = get_gpu_memory_peak_mb()

    print("-" * 70)
    print(f"Training complete!")
    print(f"  Best val acc: {best_val_acc:.1f}% at epoch {best_epoch}")
    print(f"  Total time: {total_training_time:.1f}s ({total_training_time/60:.1f} min)")
    print(f"  Peak GPU memory: {gpu_peak_memory:.0f} MB")
    print(f"  Avg throughput: {np.mean(history['samples_per_sec']):.0f} samples/sec")

    # Load best model and test
    checkpoint = torch.load(checkpoint_dir / 'best_model.pth', weights_only=True)
    model.load_state_dict(checkpoint['model_state_dict'])

    print("\nEvaluating on test set...")
    test_acc, class_acc = test_model(model, test_loader, device)
    print(f"Test Accuracy: {test_acc:.2f}%")
    print("\nPer-class accuracy:")
    for cls, acc in class_acc.items():
        print(f"  {cls}: {acc:.1f}%")

    # Comprehensive results
    results = {
        'model': model_name,
        'normalize': args.normalize,
        'timestamp': datetime.now().isoformat(),
        'seed': args.seed,
        # Model info
        'num_params': num_params,
        # Performance
        'best_val_acc': best_val_acc,
        'best_epoch': best_epoch,
        'test_acc': test_acc,
        'class_acc': class_acc,
        'epochs_trained': epoch,
        # Timing
        'total_training_time_sec': total_training_time,
        'avg_epoch_time_sec': np.mean(history['epoch_time']),
        'avg_train_time_sec': np.mean(history['train_time']),
        'avg_val_time_sec': np.mean(history['val_time']),
        # Throughput
        'avg_samples_per_sec': np.mean(history['samples_per_sec']),
        'max_samples_per_sec': max(history['samples_per_sec']),
        # GPU
        'gpu_info': gpu_info,
        'gpu_peak_memory_mb': gpu_peak_memory,
        'avg_gpu_memory_mb': np.mean(history['gpu_memory_mb']),
        # Config
        'config': {
            'batch_size': args.batch_size,
            'num_frames': args.num_frames,
            'lr': args.lr,
            'epochs': args.epochs,
        }
    }

    with open(checkpoint_dir / 'results.json', 'w') as f:
        json.dump(results, f, indent=2)

    # Final history save
    with open(checkpoint_dir / 'history.json', 'w') as f:
        json.dump(history, f, indent=2)

    print(f"\nResults saved to {checkpoint_dir}")
    print("=" * 60)

    return results


# =============================================================================
# Main
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description='Train Skeleton Action Recognition Models')

    # Model selection
    parser.add_argument('--model', type=str, default='minimal_base',
                        choices=list(MODELS.keys()) + ['all', 'minimal', 'advanced'],
                        help='Model to train (or "all", "minimal", "advanced")')

    # Data
    parser.add_argument('--skeleton_dir', type=str, default='./skeleton_cache_new')
    parser.add_argument('--checkpoint_dir', type=str, default='./checkpoints')
    parser.add_argument('--num_frames', type=int, default=64)

    # Training
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--patience', type=int, default=20)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--seed', type=int, default=42)

    # Normalization flag
    parser.add_argument('--normalize', dest='normalize', action='store_true',
                        help='Use anatomical normalization')
    parser.add_argument('--no-normalize', dest='normalize', action='store_false',
                        help='Do not use anatomical normalization')
    parser.set_defaults(normalize=True)

    args = parser.parse_args()

    # Determine which models to train
    if args.model == 'all':
        models_to_train = list(MODELS.keys())
    elif args.model == 'minimal':
        models_to_train = ['minimal_base', 'minimal_residual', 'minimal_se']
    elif args.model == 'advanced':
        models_to_train = ['advanced_base', 'advanced_residual', 'advanced_se']
    else:
        models_to_train = [args.model]

    # Train models
    all_results = {}
    for model_name in models_to_train:
        results = train_model(model_name, args)
        all_results[model_name] = results

    # Summary
    if len(all_results) > 1:
        print("\n" + "=" * 60)
        print("SUMMARY")
        print("=" * 60)
        norm_str = "WITH" if args.normalize else "WITHOUT"
        print(f"Normalization: {norm_str}")
        print("-" * 60)
        print(f"{'Model':<20} {'Params':>10} {'Val Acc':>10} {'Test Acc':>10}")
        print("-" * 60)
        for name, res in all_results.items():
            print(f"{name:<20} {res['num_params']:>10,} {res['best_val_acc']:>9.1f}% {res['test_acc']:>9.2f}%")
        print("=" * 60)


if __name__ == '__main__':
    main()
