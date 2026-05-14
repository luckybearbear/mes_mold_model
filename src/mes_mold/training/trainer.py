"""训练器 - 企业级训练循环"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

from mes_mold.config.settings import AppConfig
from mes_mold.model.transformer import MesMoldMiniModel
from mes_mold.training.callbacks import EarlyStopping, MetricsLog, ModelCheckpoint
from mes_mold.training.scheduler import build_scheduler

logger = logging.getLogger(__name__)


class Trainer:
    """模具MES模型训练器"""

    def __init__(self, config: AppConfig, model: MesMoldMiniModel, device: torch.device):
        self.config = config
        self.model = model.to(device)
        self.device = device
        self.global_step = 0

        self.criterion = nn.CrossEntropyLoss(ignore_index=0)  # pad_id=0
        self.optimizer = optim.AdamW(
            model.parameters(),
            lr=config.training.learning_rate,
            weight_decay=config.training.weight_decay,
        )

        self.checkpoint = ModelCheckpoint(
            best_path=config.paths.model_save,
            last_path=config.paths.last_model_save,
            save_best=config.training.checkpoint.save_best,
            save_every_n=config.training.checkpoint.save_every_n_epochs,
        )
        self.early_stopping = EarlyStopping(
            patience=config.training.early_stopping.patience,
            min_delta=config.training.early_stopping.min_delta,
        )

    def train_epoch(self, dataloader: DataLoader) -> float:
        self.model.train()
        total_loss = 0.0
        num_batches = len(dataloader)

        pbar = tqdm(dataloader, desc="Training", leave=False)
        for batch_inputs, batch_labels in pbar:
            batch_inputs = batch_inputs.to(self.device)
            batch_labels = batch_labels.to(self.device)

            outputs = self.model(batch_inputs)
            logits = outputs[0] if isinstance(outputs, tuple) else outputs
            loss = self.criterion(
                logits.reshape(-1, self.config.model.vocab_size),
                batch_labels.reshape(-1),
            )

            self.optimizer.zero_grad()
            loss.backward()
            if self.config.training.grad_clip_norm > 0:
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), self.config.training.grad_clip_norm
                )
            self.optimizer.step()

            if self.scheduler is not None:
                self.scheduler.step()

            total_loss += loss.item()
            self.global_step += 1
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        return total_loss / max(num_batches, 1)

    @torch.no_grad()
    def evaluate(self, dataloader: DataLoader) -> float:
        self.model.eval()
        total_loss = 0.0
        num_batches = len(dataloader)

        for batch_inputs, batch_labels in dataloader:
            batch_inputs = batch_inputs.to(self.device)
            batch_labels = batch_labels.to(self.device)

            outputs = self.model(batch_inputs)
            logits = outputs[0] if isinstance(outputs, tuple) else outputs
            loss = self.criterion(
                logits.reshape(-1, self.config.model.vocab_size),
                batch_labels.reshape(-1),
            )
            total_loss += loss.item()

        return total_loss / max(num_batches, 1)

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
    ) -> list[MetricsLog]:
        steps_per_epoch = len(train_loader)
        self.scheduler = build_scheduler(
            self.optimizer, self.config.training, steps_per_epoch
        )

        history: list[MetricsLog] = []
        logger.info("开始训练: 设备=%s, 参数量=%d", self.device, self.model.count_parameters())

        for epoch in range(1, self.config.training.epochs + 1):
            start_time = time.time()
            train_loss = self.train_epoch(train_loader)

            lr = self.optimizer.param_groups[0]["lr"]
            val_loss: Optional[float] = None
            is_best = False

            if val_loader is not None and (
                epoch % self.config.training.validation.eval_every_n_epochs == 0
                or epoch == self.config.training.epochs
            ):
                val_loss = self.evaluate(val_loader)
                is_best = self.early_stopping(val_loss)

            epoch_time = time.time() - start_time

            log = MetricsLog(
                epoch=epoch,
                train_loss=train_loss,
                val_loss=val_loss,
                learning_rate=lr,
                best=is_best,
            )
            history.append(log)

            msg = f"Epoch {epoch}/{self.config.training.epochs} | 训练损失={train_loss:.4f} | 时间={epoch_time:.1f}s | LR={lr:.2e}"
            if val_loss is not None:
                msg += f" | 验证损失={val_loss:.4f}"
            logger.info(msg)

            self.checkpoint.save(self.model, epoch, val_loss if val_loss is not None else train_loss, is_best)

            if self.early_stopping.should_stop:
                logger.info("训练提前结束于第 %d 轮", epoch)
                break

        return history

    def save_final_model(self, tokenizer_path: str):
        """保存最终模型权重（纯state_dict，便于推理加载）"""
        final_path = Path(self.config.paths.model_save).with_suffix(".final.pth")
        torch.save(self.model.state_dict(), final_path)
        logger.info("最终模型已保存至 %s", final_path)
