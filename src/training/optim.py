"""Optimizer and scheduler factories."""

import torch
from torch import nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler

from src.config import (
    OptimizerConfig,
    OptimizerType,
    SchedulerConfig,
    SchedulerType,
)


def build_optimizer(model: nn.Module, optimizer_cfg: OptimizerConfig) -> Optimizer:
    """Build an optimizer over trainable parameters.

    Args:
        model (nn.Module): Model whose trainable parameters are optimized.
        optimizer_cfg (OptimizerConfig): Optimizer configuration dataclass.

    Returns:
        Optimizer: Configured optimizer.

    Raises:
        ValueError: If the optimizer name is unsupported or no parameters require grad.
    """
    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        raise ValueError("No trainable parameters found (all requires_grad=False)")
    name = optimizer_cfg.optimizer_type
    if name == OptimizerType.ADAM:
        return torch.optim.Adam(
            params,
            lr=optimizer_cfg.lr,
            weight_decay=optimizer_cfg.weight_decay,
        )
    if name == OptimizerType.ADAMW:
        return torch.optim.AdamW(
            params,
            lr=optimizer_cfg.lr,
            weight_decay=optimizer_cfg.weight_decay,
        )
    if name == OptimizerType.SGD:
        return torch.optim.SGD(
            params,
            lr=optimizer_cfg.lr,
            weight_decay=optimizer_cfg.weight_decay,
        )
    raise ValueError(
        f"Unknown optimizer {optimizer_cfg.optimizer_type!r}; available: adam, adamw, sgd"
    )


def build_scheduler(optimizer: Optimizer, scheduler_cfg: SchedulerConfig) -> LRScheduler:
    """Build a learning-rate scheduler.

    Args:
        optimizer (Optimizer): Optimizer to schedule.
        scheduler_cfg (SchedulerConfig): Scheduler configuration dataclass.

    Returns:
        LRScheduler: Configured scheduler (constant for ``none``).

    Raises:
        ValueError: If the scheduler name is unsupported.
    """
    name = scheduler_cfg.scheduler_type
    if name == SchedulerType.TYPE3:
        return torch.optim.lr_scheduler.LambdaLR(
            optimizer,
            lr_lambda=lambda epoch: 1.0 if epoch < 3 else 0.9 ** (epoch - 3),
        )
    if name == SchedulerType.STEP:
        return torch.optim.lr_scheduler.StepLR(
            optimizer,
            step_size=scheduler_cfg.step_size,
            gamma=scheduler_cfg.decay_gamma,
        )
    if name == SchedulerType.NONE:
        return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda _: 1.0)
    raise ValueError(
        f"Unknown scheduler {scheduler_cfg.scheduler_type!r}; available: type3, step, none"
    )
