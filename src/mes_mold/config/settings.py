"""配置管理模块 - 基于dataclass的类型安全配置"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import yaml


@dataclass
class ModelConfig:
    vocab_size: int = 8192
    d_model: int = 128
    n_heads: int = 4
    n_kv_heads: int = 2        # GQA: KV头数，小于n_heads可减少KV缓存
    n_layers: int = 4
    seq_len: int = 256
    dropout: float = 0.1
    tie_word_embeddings: bool = True  # 权重绑定
    rope_theta: float = 1e6          # RoPE基频

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    def __post_init__(self):
        if self.d_model % self.n_heads != 0:
            raise ValueError(f"d_model({self.d_model}) must be divisible by n_heads({self.n_heads})")
        if self.n_heads % (self.n_kv_heads or self.n_heads) != 0:
            raise ValueError(f"n_heads({self.n_heads}) must be divisible by n_kv_heads({self.n_kv_heads})")


@dataclass
class TokenizerConfig:
    type: str = "char"
    special_tokens: List[str] = field(default_factory=lambda: ["<pad>", "<unk>", "<bos>", "<eos>"])


@dataclass
class EarlyStoppingConfig:
    patience: int = 10
    min_delta: float = 0.001


@dataclass
class CheckpointConfig:
    save_every_n_epochs: int = 10
    save_best: bool = True


@dataclass
class ValidationConfig:
    split_ratio: float = 0.1
    eval_every_n_epochs: int = 5


@dataclass
class TrainingConfig:
    batch_size: int = 8
    epochs: int = 50
    learning_rate: float = 3e-4
    weight_decay: float = 0.01
    grad_clip_norm: float = 1.0
    warmup_steps: int = 100
    scheduler: str = "cosine"
    early_stopping: EarlyStoppingConfig = field(default_factory=EarlyStoppingConfig)
    checkpoint: CheckpointConfig = field(default_factory=CheckpointConfig)
    validation: ValidationConfig = field(default_factory=ValidationConfig)


@dataclass
class PathsConfig:
    raw_data: str = "data/raw/corpus.txt"
    processed_data: str = "data/processed/cleaned_corpus.txt"
    tokenizer_save: str = "checkpoints/tokenizer.pkl"
    model_save: str = "checkpoints/best_model.pth"
    last_model_save: str = "checkpoints/last_model.pth"
    log_dir: str = "logs"


@dataclass
class AppConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    tokenizer: TokenizerConfig = field(default_factory=TokenizerConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    paths: PathsConfig = field(default_factory=PathsConfig)
    device: str = "auto"
    seed: int = 42

    def resolve_device(self) -> str:
        if self.device == "auto":
            import torch
            return "cuda" if torch.cuda.is_available() else "cpu"
        return self.device

    def resolve_paths(self, base_dir: Optional[str] = None):
        base = Path(base_dir) if base_dir else Path.cwd()
        for attr_name in ["raw_data", "processed_data", "tokenizer_save", "model_save", "last_model_save", "log_dir"]:
            raw_path = getattr(self.paths, attr_name)
            if not Path(raw_path).is_absolute():
                setattr(self.paths, attr_name, str(base / raw_path))


def load_config(config_path: str) -> AppConfig:
    with open(config_path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    model_cfg = ModelConfig(**raw.get("model", {}))
    tokenizer_cfg = TokenizerConfig(**raw.get("tokenizer", {}))
    training_raw = raw.get("training", {})

    es_raw = training_raw.pop("early_stopping", {})
    ckpt_raw = training_raw.pop("checkpoint", {})
    val_raw = training_raw.pop("validation", {})

    training_cfg = TrainingConfig(
        **training_raw,
        early_stopping=EarlyStoppingConfig(**es_raw),
        checkpoint=CheckpointConfig(**ckpt_raw),
        validation=ValidationConfig(**val_raw),
    )
    paths_cfg = PathsConfig(**raw.get("paths", {}))

    config = AppConfig(
        model=model_cfg,
        tokenizer=tokenizer_cfg,
        training=training_cfg,
        paths=paths_cfg,
        device=raw.get("device", "auto"),
        seed=raw.get("seed", 42),
    )

    config_dir = str(Path(config_path).parent.parent)
    config.resolve_paths(config_dir)
    return config
