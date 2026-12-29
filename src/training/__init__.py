"""
Training and federated learning modules.
"""
from .train_utils import (
    compute_metrics,
    train_one_epoch,
    predict_proba,
    evaluate,
)
from .federated import (
    partition_iid,
    partition_non_iid,
    aggregate_models,
)

__all__ = [
    'compute_metrics',
    'train_one_epoch',
    'predict_proba',
    'evaluate',
    'partition_iid',
    'partition_non_iid',
    'aggregate_models',
]
