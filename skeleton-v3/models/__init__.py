"""
Skeleton Action Recognition Models (3D CNN only)

Models organized by complexity:

Tiny (~5-10K params):
    - TinyBase: Single-stage 3D CNN
    - TinySE: Single-stage with SE

Minimal (~66K params):
    - MinimalBase: Simple 2-stage 3D CNN
    - MinimalResidual: 2-stage with skip connections
    - MinimalSE: 2-stage with Squeeze-and-Excitation

Advanced (~210K params):
    - AdvancedBase: 3-stage 3D CNN
    - AdvancedResidual: 3-stage with skip connections
    - AdvancedSE: 3-stage with Squeeze-and-Excitation
"""

from .tiny_base import TinyBase
from .tiny_se import TinySE

from .minimal_base import MinimalBase
from .minimal_residual import MinimalResidual
from .minimal_se import MinimalSE

from .advanced_base import AdvancedBase
from .advanced_residual import AdvancedResidual
from .advanced_se import AdvancedSE


# Model registry for easy access (3D CNN only)
MODELS = {
    # Tiny models (~5-10K params)
    'tiny_base': TinyBase,
    'tiny_se': TinySE,
    # Minimal models (~66K params)
    'minimal_base': MinimalBase,
    'minimal_residual': MinimalResidual,
    'minimal_se': MinimalSE,
    # Advanced models (~210K params)
    'advanced_base': AdvancedBase,
    'advanced_residual': AdvancedResidual,
    'advanced_se': AdvancedSE,
}


def get_model(name, **kwargs):
    """
    Get model by name.

    Args:
        name: One of 'minimal_base', 'minimal_residual', 'minimal_se',
              'advanced_base', 'advanced_residual', 'advanced_se'
        **kwargs: Arguments passed to model constructor

    Returns:
        Model instance
    """
    if name not in MODELS:
        raise ValueError(f"Unknown model: {name}. Available: {list(MODELS.keys())}")
    return MODELS[name](**kwargs)


def count_parameters(model):
    """Count trainable parameters in a model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


__all__ = [
    'TinyBase', 'TinySE',
    'MinimalBase', 'MinimalResidual', 'MinimalSE',
    'AdvancedBase', 'AdvancedResidual', 'AdvancedSE',
    'MODELS', 'get_model', 'count_parameters',
]
