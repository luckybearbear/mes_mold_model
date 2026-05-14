#!/usr/bin/env python
"""训练脚本"""

import argparse
import logging
import os
import random
import sys
from pathlib import Path

# Fix OpenMP duplicate library issue on Windows + Anaconda
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import torch

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from mes_mold.config.settings import load_config
from mes_mold.data.dataset import create_datasets
from mes_mold.data.tokenizer import CharTokenizer
from mes_mold.model.transformer import MesMoldMiniModel
from mes_mold.training.trainer import Trainer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("logs/training.log", encoding="utf-8"),
    ],
)


def set_seed(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main():
    parser = argparse.ArgumentParser(description="模具MES模型训练")
    parser.add_argument("--config", default="configs/train.yaml", help="配置文件路径")
    args = parser.parse_args()

    config = load_config(args.config)
    set_seed(config.seed)

    logging.info("配置加载完成: %s", args.config)

    device = torch.device(config.resolve_device())
    logging.info("使用设备: %s", device)

    tokenizer = CharTokenizer(special_tokens=config.tokenizer.special_tokens)
    with open(config.paths.processed_data, "r", encoding="utf-8") as f:
        corpus_text = f.read()
    tokenizer.build_vocab(corpus_text, max_vocab_size=config.model.vocab_size)
    tokenizer.save(config.paths.tokenizer_save)
    logging.info("Tokenizer已保存")

    train_ds, val_ds = create_datasets(
        config.paths.processed_data,
        tokenizer,
        seq_len=config.model.seq_len,
        val_ratio=config.training.validation.split_ratio,
        seed=config.seed,
    )

    from torch.utils.data import DataLoader

    train_loader = DataLoader(train_ds, batch_size=config.training.batch_size, shuffle=True)
    val_loader = None
    if val_ds is not None:
        val_loader = DataLoader(val_ds, batch_size=config.training.batch_size, shuffle=False)

    model = MesMoldMiniModel(config.model)
    logging.info("模型参数量: %d", model.count_parameters())

    trainer = Trainer(config, model, device)
    history = trainer.fit(train_loader, val_loader)
    trainer.save_final_model(config.paths.tokenizer_save)

    logging.info("训练完成，共 %d 轮", len(history))


if __name__ == "__main__":
    main()
