"""学习率调度器"""

import math

import torch

from mes_mold.config.settings import TrainingConfig


class CosineWarmupScheduler(torch.optim.lr_scheduler._LRScheduler):
    """带warmup的余弦退火学习率调度器"""

    def __init__(self, optimizer, warmup_steps: int, max_steps: int, min_lr: float = 0.0, last_epoch=-1):
        self.warmup_steps = warmup_steps
        self.max_steps = max_steps
        self.min_lr = min_lr
        super().__init__(optimizer, last_epoch)

    def get_lr(self):
        if self.last_epoch < self.warmup_steps:
            return [base_lr * (self.last_epoch + 1) / self.warmup_steps for base_lr in self.base_lrs]

        progress = (self.last_epoch - self.warmup_steps) / max(1, self.max_steps - self.warmup_steps)
        return [
            self.min_lr + (base_lr - self.min_lr) * 0.5 * (1 + math.cos(math.pi * progress))
            for base_lr in self.base_lrs
        ]


def build_scheduler(optimizer: torch.optim.Optimizer, config: TrainingConfig, steps_per_epoch: int):
    max_steps = config.epochs * steps_per_epoch
    if config.scheduler == "cosine":
        return CosineWarmupScheduler(optimizer, config.warmup_steps, max_steps)
    elif config.scheduler == "step":
        return torch.optim.lr_scheduler.StepLR(optimizer, step_size=max(1, config.epochs // 3), gamma=0.5)
    else:
        return torch.optim.lr_scheduler.ConstantLR(optimizer, factor=1.0)
