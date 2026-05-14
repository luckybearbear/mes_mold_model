"""训练回调模块"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


@dataclass
class MetricsLog:
    epoch: int
    train_loss: float
    val_loss: Optional[float] = None
    learning_rate: float = 0.0
    best: bool = False


class EarlyStopping:
    """早停回调"""

    def __init__(self, patience: int = 10, min_delta: float = 0.001):
        self.patience = patience
        self.min_delta = min_delta
        self.best_loss = float("inf")
        self.counter = 0
        self.should_stop = False

    def __call__(self, val_loss: float) -> bool:
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
            return True
        self.counter += 1
        if self.counter >= self.patience:
            self.should_stop = True
            logger.info("早停触发: %d 轮未改善", self.patience)
        return False


class ModelCheckpoint:
    """模型检查点保存"""

    def __init__(self, best_path: str, last_path: str, save_best: bool = True, save_every_n: int = 10):
        self.best_path = Path(best_path)
        self.last_path = Path(last_path)
        self.save_best = save_best
        self.save_every_n = save_every_n
        self.best_loss = float("inf")

    def save(self, model: nn.Module, epoch: int, loss: float, is_best: bool = False):
        state = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "loss": loss,
        }

        if is_best and self.save_best and loss < self.best_loss:
            self.best_loss = loss
            self.best_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(state, self.best_path)
            logger.info("最佳模型已保存至 %s (loss=%.4f)", self.best_path, loss)

        if epoch % self.save_every_n == 0 or epoch == 1:
            self.last_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(state, self.last_path)
            logger.info("检查点已保存至 %s (epoch=%d)", self.last_path, epoch)
