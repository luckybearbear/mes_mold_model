"""PyTorch Dataset模块 - 模具MES语料数据集"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Optional, Tuple

import torch
from torch.utils.data import Dataset, random_split

from mes_mold.data.tokenizer import CharTokenizer

logger = logging.getLogger(__name__)


def jsonl_to_train_text(obj: dict) -> str:
    """将JSON对象转换为模型训练文本格式"""
    task = obj.get("task", "")
    if task == "route":
        return f"|task|route|{obj['mold_type']}|{obj['cavity']}|{obj['material']}|output|{obj['output']}|end|"
    elif task == "hours":
        return f"|task|hours|{obj['mold_type']}|{obj['process']}|output|{obj['output']}|end|"
    elif task == "issue":
        proc = obj.get("process", "")
        mold = obj.get("mold_type", "")
        if proc:
            return f"|task|issue|{obj['symptom']}|{proc}|{mold}|output|{obj['output']}|end|"
        return f"|task|issue|{obj['symptom']}|{mold}|output|{obj['output']}|end|"
    return json.dumps(obj, ensure_ascii=False)


class MesMoldDataset(Dataset):
    """模具MES语料数据集

    支持JSONL或纯文本格式。JSONL会被自动转换为|task|...|output|...|end|训练格式。
    """

    def __init__(self, data_path: str, tokenizer: CharTokenizer, seq_len: int = 256):
        self.tokenizer = tokenizer
        self.seq_len = seq_len
        self.samples: list[torch.Tensor] = []

        path = Path(data_path)
        if not path.exists():
            raise FileNotFoundError(f"数据文件不存在: {path}")

        is_jsonl = path.suffix.lower() in (".jsonl", ".json")
        raw_text = path.read_text(encoding="utf-8", errors="ignore")

        for line in raw_text.split("\n"):
            line = line.strip()
            if not line:
                continue
            if is_jsonl:
                try:
                    obj = json.loads(line)
                    train_text = jsonl_to_train_text(obj)
                except json.JSONDecodeError:
                    logger.warning("跳过无效JSON行: %s", line[:50])
                    continue
            else:
                train_text = line
            encoded = tokenizer.encode(train_text, max_len=seq_len, add_bos=False, add_eos=True)
            self.samples.append(encoded)

        logger.info("数据集加载完成: %d 条样本", len(self.samples))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        tokens = self.samples[idx]
        input_ids = tokens[:-1]
        labels = tokens[1:]
        return input_ids, labels


def create_datasets(
    data_path: str,
    tokenizer: CharTokenizer,
    seq_len: int = 256,
    val_ratio: float = 0.1,
    seed: int = 42,
) -> Tuple[MesMoldDataset, Optional[MesMoldDataset]]:
    """创建训练集和验证集"""
    full_dataset = MesMoldDataset(data_path, tokenizer, seq_len)

    if val_ratio <= 0 or len(full_dataset) < 5:
        return full_dataset, None

    val_size = max(1, int(len(full_dataset) * val_ratio))
    train_size = len(full_dataset) - val_size

    generator = torch.Generator().manual_seed(seed)
    train_ds, val_ds = random_split(full_dataset, [train_size, val_size], generator=generator)
    logger.info("训练集: %d 条, 验证集: %d 条", train_size, val_size)
    return train_ds, val_ds
